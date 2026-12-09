"""Third-party sensitivity: the measurable violation of IIA.

For a market with alternatives i != j and a third alternative k, we perturb only
the attributes of k and record the induced change in the conditional share

    pi_{i|j} = q_i / (q_i + q_j),

which is the quantity that Luce's choice axiom holds fixed. A model that cannot
move pi_{i|j} by perturbing k satisfies independence of irrelevant alternatives
exactly, and therefore cannot represent the context effects it was built for.

The index is defined on conditional shares rather than log-odds so that it is
well defined for normalisations that produce exact zeros.
"""
import numpy as np
import torch


@torch.no_grad()
def third_party_sensitivity(model, x, past, mask=None, magnitudes=(0.5, 1.0, 2.0), seed=0):
    """Max |change in pi_{i|j}| over third-party perturbations of k.

    Returns the maximum over markets, over (i, j, k) triples with k not in {i, j},
    and over perturbation magnitudes. Exactly zero indicates forced IIA.
    """
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if mask is None:
        mask = torch.ones_like(past, dtype=torch.bool)
    b = x.shape[1]
    if b < 3:
        raise ValueError("Third-party sensitivity needs at least three alternatives")
    base = model.log_composition(x, past, mask)
    worst = 0.0
    for k in range(b):
        for scale in magnitudes:
            noise = torch.randn(x.shape, generator=generator).to(x.device) * scale
            perturbed = x.clone()
            perturbed[:, k, :] = x[:, k, :] + noise[:, k, :]
            moved = model.log_composition(perturbed, past, mask)
            for i in range(b):
                for j in range(i + 1, b):
                    if k in (i, j):
                        continue
                    valid = mask[:, i] & mask[:, j] & mask[:, k]
                    if not valid.any():
                        continue
                    before = _conditional(base, i, j)[valid]
                    after = _conditional(moved, i, j)[valid]
                    worst = max(worst, float((after - before).abs().max()))
    return worst


def _conditional(log_q, i, j):
    """q_i/(q_i+q_j) = sigmoid(log q_i - log q_j), stable under underflow."""
    return torch.sigmoid(log_q[:, i] - log_q[:, j])


@torch.no_grad()
def context_gradient_norm(model, x, past, mask=None):
    """Norm of d(conditional share)/d(third-party attributes), a local counterpart."""
    model.eval()
    if mask is None:
        mask = torch.ones_like(past, dtype=torch.bool)
    xg = x.clone().requires_grad_(True)
    with torch.enable_grad():
        log_q = model.log_composition(xg, past, mask)
        ratio = _conditional(log_q, 0, 1).sum()
        grad, = torch.autograd.grad(ratio, xg)
    third = grad[:, 2:, :].detach()
    return float(third.abs().max())
