"""The drifting loss of Deng et al., "Generative Modeling via Drifting" (official JAX code: github.com/lambertae/drifting).

The generated samples act as negatives, and the positives are drawn fresh from the training split (no sample queue).
"""
import torch
import torch.nn.functional as F

TEMPERATURES = (0.02, 0.05, 0.2)


def cdist(x, y, eps=1e-8):
    """[B, N, D] x [B, M, D] -> [B, N, M] Euclidean distances."""
    xydot = torch.einsum('bnd,bmd->bnm', x, y)
    xnorms = torch.einsum('bnd,bnd->bn', x, x)
    ynorms = torch.einsum('bmd,bmd->bm', y, y)
    sq_dist = xnorms[:, :, None] + ynorms[:, None, :] - 2 * xydot
    return torch.sqrt(torch.clamp(sq_dist, min=eps))


@torch.no_grad()
def _drifted_goal(gen, pos, temps):
    """Drifted target of every generated sample, in normalised coordinates. gen: [B, N, S], pos: [B, M, S]."""
    S, N = gen.shape[-1], gen.shape[1]
    targets = torch.cat([gen, pos], dim=1)            # negatives (the generated samples), then positives
    dist = cdist(gen, targets)
    scale = dist.mean()
    scale_inputs = torch.clamp(scale / S ** 0.5, min=1e-3)   # normalise coordinates to order 1
    gen_scaled = gen / scale_inputs
    targets_scaled = targets / scale_inputs
    dist_normed = dist / torch.clamp(scale, min=1e-3)
    # a generated sample does not interact with itself
    self_mask = F.pad(torch.eye(N, dtype=torch.float32, device=gen.device), (0, pos.shape[1])).unsqueeze(0)
    dist_normed = dist_normed + self_mask * 100.0

    force = torch.zeros_like(gen_scaled)
    for R in temps:
        logits = -dist_normed / R
        affinity = torch.sqrt(torch.clamp(F.softmax(logits, dim=-1) * F.softmax(logits, dim=-2), min=1e-6))
        aff_neg, aff_pos = affinity[:, :, :N], affinity[:, :, N:]
        coeff = torch.cat([-aff_neg * aff_pos.sum(dim=-1, keepdim=True),
                           aff_pos * aff_neg.sum(dim=-1, keepdim=True)], dim=2)
        force_R = torch.einsum('biy,byx->bix', coeff, targets_scaled) - coeff.sum(dim=-1)[..., None] * gen_scaled
        # each temperature's field is normalised to unit mean squared norm
        force = force + force_R / torch.sqrt(torch.clamp((force_R ** 2).mean(), min=1e-8))
    return gen_scaled + force, scale_inputs


def drift_loss(gen, pos, temps=TEMPERATURES):
    """gen: [B, N, S] generated features (with gradient); pos: [B, M, S] positives. -> loss [B]: mean squared distance
    of the (normalised) generated features to their stop-gradient drifted goal."""
    gen, pos = gen.float(), pos.float()
    goal, scale_inputs = _drifted_goal(gen.detach(), pos, temps)
    return torch.mean((gen / scale_inputs - goal) ** 2, dim=(-1, -2))


def drifting_loss(gen_feats, pos_feats, temps=TEMPERATURES):
    """Sum of the drifting loss over the feature dict (in the dict's insertion order).

    gen_feats / pos_feats: {name: (B_gen, T, D)} / {name: (B_pos, T, D)}; every token position is its own drifting
    problem over the batch."""
    loss = 0.0
    for key, gen in gen_feats.items():
        loss += drift_loss(gen.permute(1, 0, 2), pos_feats[key].to(gen.device).permute(1, 0, 2), temps).mean()
    return loss
