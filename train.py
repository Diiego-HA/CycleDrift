"""Train CycleDrift / CycleDrift-Z with the paper's recipe.

    python train.py --data_dir data/afhq_cat2dog --output_dir runs/cat2dog_cycledrift --method cycledrift
    python train.py --data_dir data/edges2shoes --output_dir runs/e2s_cycledrift_z --method cycledrift-z

<data_dir> holds trainA/ and trainB/. Two one-step DiT-B/2 generators G_AB, G_BA in SD-VAE latent space are trained
jointly: drifting loss of each translation against real target samples (features of a frozen extractor), cycle L1
between G_BA(G_AB(a)) and a (and B -> A -> B), and for CycleDrift-Z a discrete code per output domain with recovery
encoders (code cross-entropy, straight-through Gumbel return leg).

Precision follows the GPU: bf16 autocast on compute capability >= 8 (A100, H100, RTX 30xx+), fp32 otherwise.
"""
import argparse
import os
import time

import cycledrift  # noqa: F401  (its compat shims must run before diffusers / transformers are imported)

import torch
import torch.nn.functional as F

from cycledrift import config as C
from cycledrift.checkpoint import load_checkpoint, save_checkpoint, save_ema
from cycledrift.data import LatentPool, build_latent_cache, build_packed_pixels
from cycledrift.drift_loss import drifting_loss
from cycledrift.features import FEATURES, build_feature_extractor
from cycledrift.generator import build_generator, model_config
from cycledrift.vae import load_vae, make_pixel_decoder

CHECKPOINT = 'checkpoint.pt'


def training_dtype(device):
    """bf16 autocast iff the GPU has compute capability >= 8, else fp32 (the paper's rule)."""
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float32


def lr_factor_fn(lr, warmup_steps):
    """LambdaLR factor: linear warm-up max(1e-6 / lr, step / warmup_steps), then constant 1."""
    def factor(step):
        if step < warmup_steps:
            return max(1e-6 / lr, step / max(1, warmup_steps))
        return 1.0
    return factor


def code_config(args):
    """-> (code tokens of G_AB, code tokens of G_BA): a generator takes one code iff its OUTPUT domain is coded."""
    if args.method != 'cycledrift-z':
        return 0, 0
    return int('B' in args.code_domains), int('A' in args.code_domains)


def build_generators(args, device):
    """G_AB then G_BA (this order fixes the seeded initialisation), each with its EMA shadow initialised."""
    tokens_ab, tokens_ba = code_config(args)
    gens = {}
    for name, tokens in (('AB', tokens_ab), ('BA', tokens_ba)):
        G = build_generator(model_config(style_tokens=tokens, style_codebook=args.codebook_size),
                            ema_decay=args.ema_decay, grad_checkpoint=True).to(device)
        G.init_ema()
        G.train()
        gens[name] = G
    return gens


def build_optimizers(gens, args):
    """One AdamW + LambdaLR schedule per generator."""
    warmup_steps = max(1, int(args.warmup_frac * args.steps))
    opts, scheds = {}, {}
    for name, G in gens.items():
        opts[name] = torch.optim.AdamW(list(G.parameters()), lr=args.lr, betas=C.BETAS,
                                       weight_decay=args.weight_decay)
        scheds[name] = torch.optim.lr_scheduler.LambdaLR(opts[name], lr_factor_fn(args.lr, warmup_steps))
    return opts, scheds


def _recover(G, cond, fake, ret_cond, ret_real, code, float_type):
    """Recovery encoder of a coded output domain (CycleDrift-Z), e.g. for B = output of G_AB:
    (1) cross-entropy of E(real_A, fake_B) against the code that produced fake_B;
    (2) the code for the return leg rec_B = G_AB(fake_A, .): E(fake_A, real_B) as a hard (straight-through)
        Gumbel-softmax one-hot over the codebook (tau 1)."""
    with torch.amp.autocast('cuda', dtype=float_type):
        logits_fake = G.style_encoder(cond, fake)
        logits_real = G.style_encoder(ret_cond, ret_real)
    K = G.style_codebook
    ce = F.cross_entropy(logits_fake.float().reshape(-1, K), code.reshape(-1))
    ret_code = F.gumbel_softmax(logits_real.float(), tau=1.0, hard=True, dim=-1)
    return ce, ret_code


def train_step(gens, opts, scheds, pools, E, decode_pixels, args, float_type, device):
    """One joint step of both generators. pools: {'A': LatentPool, 'B': LatentPool}; decode_pixels: differentiable
    latent -> image decoder (pixel-space extractors only, else None). Returns the (detached) loss terms."""
    G_ab, G_ba = gens['AB'], gens['BA']
    n, n_pos = args.batch_size, args.num_positives
    pixel_features = E.input_space == 'pixel'

    real_a = pools['A'].draw(n, device)
    real_b = pools['B'].draw(n, device)
    if not pixel_features:
        pos_a = pools['A'].draw(n_pos, device)
        pos_b = pools['B'].draw(n_pos, device)

    for opt in opts.values():
        opt.zero_grad(set_to_none=True)

    code_b = G_ab.sample_style(n, device)   # codes of the outputs (None for an uncoded domain)
    code_a = G_ba.sample_style(n, device)
    with torch.amp.autocast('cuda', dtype=float_type):
        fake_b = G_ab(real_a, code_b)
        fake_a = G_ba(real_b, code_a)
        if pixel_features:
            # Pixel extractor (DINOv2): real training images as positives, decoded translations as samples.
            with torch.no_grad():
                feat_pos_a = E.get_drifting_features(pools['A'].draw_pixels(n_pos, device), chunk_size=16)
                feat_pos_b = E.get_drifting_features(pools['B'].draw_pixels(n_pos, device), chunk_size=16)
            feat_fake_a = E.get_drifting_features(decode_pixels(fake_a))
            feat_fake_b = E.get_drifting_features(decode_pixels(fake_b))
        else:
            with torch.no_grad():
                feat_pos_a = E.get_drifting_features(pos_a, chunk_size=16)
                feat_pos_b = E.get_drifting_features(pos_b, chunk_size=16)
            feat_fake_a = E.get_drifting_features(fake_a)
            feat_fake_b = E.get_drifting_features(fake_b)
    drift_a = drifting_loss(feat_fake_a, feat_pos_a)
    drift_b = drifting_loss(feat_fake_b, feat_pos_b)

    code_loss = torch.zeros((), device=device)
    ret_code_b = ret_code_a = None   # codes of the return legs rec_B = G_AB(fake_A, .), rec_A = G_BA(fake_B, .)
    if G_ab.style_tokens > 0:
        ce_b, ret_code_b = _recover(G_ab, real_a, fake_b, fake_a, real_b, code_b, float_type)
        code_loss = code_loss + ce_b
    if G_ba.style_tokens > 0:
        ce_a, ret_code_a = _recover(G_ba, real_b, fake_a, fake_b, real_a, code_a, float_type)
        code_loss = code_loss + ce_a

    with torch.amp.autocast('cuda', dtype=float_type):
        rec_a = G_ba(fake_b, ret_code_a)
        rec_b = G_ab(fake_a, ret_code_b)
    cyc_a = F.l1_loss(rec_a.float(), real_a.float())
    cyc_b = F.l1_loss(rec_b.float(), real_b.float())

    total = drift_a + drift_b + args.lambda_cyc * (cyc_a + cyc_b) + args.lambda_lat * code_loss
    total.backward()
    for name in ('AB', 'BA'):
        torch.nn.utils.clip_grad_norm_(list(gens[name].parameters()), args.grad_clip)
    for name in ('AB', 'BA'):
        opts[name].step()
        scheds[name].step()
        gens[name].update_ema()
    return {'total': total.detach(), 'drift_a': drift_a.detach(), 'drift_b': drift_b.detach(),
            'cyc_a': cyc_a.detach(), 'cyc_b': cyc_b.detach(), 'code': code_loss.detach()}


# Hyperparameters that must not change when a run is resumed.
_RESUME_KEYS = ('method', 'code_domains', 'features', 'lambda_cyc', 'lambda_lat', 'codebook_size', 'batch_size',
                'num_positives', 'steps', 'lr', 'weight_decay', 'warmup_frac', 'grad_clip', 'ema_decay', 'seed')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True, help='dataset folder with trainA/ and trainB/')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--method', choices=('cycledrift', 'cycledrift-z'), default='cycledrift')
    ap.add_argument('--code_domains', choices=('AB', 'A', 'B'), default=None,
                    help='cycledrift-z: output domains that get a code (default: the dataset registry, else AB)')
    ap.add_argument('--features', choices=FEATURES, default=C.FEATURES, help='drifting feature extractor')
    ap.add_argument('--lambda_cyc', type=float, default=C.LAMBDA_CYC)
    ap.add_argument('--lambda_lat', type=float, default=C.LAMBDA_LAT, help='code-recovery weight (cycledrift-z)')
    ap.add_argument('--codebook_size', type=int, default=C.CODEBOOK_SIZE, help='codes per direction (cycledrift-z)')
    ap.add_argument('--batch_size', type=int, default=C.BATCH_SIZE, help='sources per direction and step')
    ap.add_argument('--num_positives', type=int, default=C.NUM_POSITIVES, help='target samples per direction and step')
    ap.add_argument('--steps', type=int, default=C.STEPS)
    ap.add_argument('--lr', type=float, default=C.LR)
    ap.add_argument('--weight_decay', type=float, default=C.WEIGHT_DECAY)
    ap.add_argument('--warmup_frac', type=float, default=C.WARMUP_FRAC)
    ap.add_argument('--grad_clip', type=float, default=C.GRAD_CLIP)
    ap.add_argument('--ema_decay', type=float, default=C.EMA_DECAY)
    ap.add_argument('--seed', type=int, default=C.SEED)
    ap.add_argument('--save_every', type=int, default=1000, help='steps between resume checkpoints')
    ap.add_argument('--resume', action='store_true', help='continue from <output_dir>/checkpoint.pt')
    ap.add_argument('--print_every', type=int, default=100)
    args = ap.parse_args(argv)
    if args.code_domains is None:
        dataset = os.path.basename(os.path.normpath(args.data_dir))
        args.code_domains = C.DATASETS.get(dataset, {}).get('code_domains', 'AB')
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('train.py needs a CUDA GPU')
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    float_type = training_dtype(device)
    os.makedirs(args.output_dir, exist_ok=True)

    # Training latents: the SD-VAE posterior of every training image and of its mirror, encoded once and cached.
    vae = load_vae(device)
    caches = {d: build_latent_cache(os.path.join(args.data_dir, f'train{d}'),
                                    os.path.join(args.data_dir, 'cache', f'train{d}'), vae, C.IMAGE_SIZE, device)
              for d in 'AB'}
    E = build_feature_extractor(args.features, device, float_type)
    decode_pixels = None
    if E.input_space == 'pixel':
        pixels = {d: build_packed_pixels(os.path.join(args.data_dir, f'train{d}'),
                                         os.path.join(args.data_dir, 'cache', f'train{d}'), C.IMAGE_SIZE)
                  for d in 'AB'}
        decode_pixels = make_pixel_decoder(vae, float_type, chunk=4)
    else:
        pixels = {'A': None, 'B': None}
        del vae
        torch.cuda.empty_cache()
    pools = {d: LatentPool(caches[d], pixels=pixels[d]) for d in 'AB'}

    gens = build_generators(args, device)
    opts, scheds = build_optimizers(gens, args)
    step = 0
    ckpt_path = os.path.join(args.output_dir, CHECKPOINT)
    if args.resume:
        if not os.path.isfile(ckpt_path):
            raise SystemExit(f'--resume: {ckpt_path} not found')
        step, extra = load_checkpoint(ckpt_path, gens, opts)   # also restores the CPU / CUDA RNG states
        changed = {k: (extra['args'][k], getattr(args, k)) for k in _RESUME_KEYS if extra['args'][k] != getattr(args, k)}
        if changed:
            raise SystemExit(f'--resume: these settings differ from the checkpoint (saved, now): {changed}')
        for name in scheds:
            scheds[name].load_state_dict(extra['schedulers'][name])
        print(f'Resumed from {ckpt_path} at step {step}')

    tokens_ab, tokens_ba = code_config(args)
    n_params = sum(p.numel() for G in gens.values() for p in G.parameters())
    print(f'{args.method} | data {args.data_dir} | features {args.features} | precision {float_type} | '
          f'codes: AB {tokens_ab} token(s), BA {tokens_ba} token(s) | {n_params / 1e6:.1f}M generator parameters | '
          f'steps {step} -> {args.steps}', flush=True)

    t0, t_step = time.time(), step
    while step < args.steps:
        losses = train_step(gens, opts, scheds, pools, E, decode_pixels, args, float_type, device)
        step += 1
        if step % args.print_every == 0 or step == args.steps:
            sec = (time.time() - t0) / max(1, step - t_step)
            t0, t_step = time.time(), step
            print(f"step {step}/{args.steps} | loss {losses['total'].item():.4f} | drift A {losses['drift_a'].item():.4f} "
                  f"B {losses['drift_b'].item():.4f} | cyc A {losses['cyc_a'].item():.4f} B {losses['cyc_b'].item():.4f}"
                  + (f" | code {losses['code'].item():.4f}" if args.method == 'cycledrift-z' else '')
                  + f" | lr {scheds['AB'].get_last_lr()[0]:.2e} | {sec:.2f} s/step", flush=True)
        if step % args.save_every == 0 and step < args.steps:
            save_checkpoint(ckpt_path, step, gens, opts,
                            extra={'schedulers': {k: s.state_dict() for k, s in scheds.items()},
                                   'args': {k: getattr(args, k) for k in _RESUME_KEYS}})

    for name, G in gens.items():
        out = save_ema(G, os.path.join(args.output_dir, name, 'params_ema'), step, args.method, name)
        print(f'EMA weights of {name} -> {out}')


if __name__ == '__main__':
    main()
