"""Stage 7 diagnostics: IIA departures measured in float64 on plausible inputs.

All functions work on compositions, not on log scores, so that they apply to the
softmax and to the clipped-linear normalisation alike. A conditional share
q_i/(q_i+q_j) is undefined when both shares are exactly zero; such pairs are
excluded and counted.
"""
import numpy as np
import torch


def _pairs(q, moved, k):
    """Absolute change of q_i/(q_i+q_j) for all i<j with k not in {i,j}."""
    b = q.shape[1]
    out = []
    for i in range(b):
        for j in range(i + 1, b):
            if k in (i, j):
                continue
            d0, d1 = q[:, i] + q[:, j], moved[:, i] + moved[:, j]
            ok = (d0 > 0) & (d1 > 0)
            out.append(((moved[:, i] / d1.clamp(min=1e-300) - q[:, i] / d0.clamp(min=1e-300)).abs())[ok])
    return torch.cat(out)


@torch.no_grad()
def diagnostics(fit, X, groups, share_rows=(0,), max_markets=512, seed=0):
    """Float64 diagnostics of a fitted stage 4 model on held-out markets.

    gaussian     the stage 4 index (Gaussian noise on all attributes of k), max.
    swap_all     donor swap of every attribute of k from another market (stage 6).
    swap_cov     donor swap of the attributes of k other than its lagged share,
                 so the lagged composition seen by the model still sums to one.
    swap_within  as swap_cov, with the donor drawn from the same market at
                 another date: a marketing mix that alternative k actually had
                 in that market.
    """
    X, groups = X[:max_markets], np.asarray(groups)[:max_markets]
    x, p, m = fit.tensors(X)
    model = fit.model.double()
    x, p = x.double(), p.double()
    q = model(x, p, m)
    b, a = x.shape[1], x.shape[2]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    within = np.arange(len(x))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        within[idx] = idx[rng.permutation(len(idx))]
    # a derangement is not required: a market drawn as its own donor contributes zero change
    cov = [c for c in range(a) if c not in share_rows]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    res = {key: [] for key in ("gaussian", "swap_all", "swap_cov", "swap_within")}
    for k in range(b):
        for scale in (0.5, 1.0, 2.0):
            moved = x.clone()
            moved[:, k, :] += (torch.randn(x.shape, generator=gen, dtype=torch.float64) * scale).to(x.device)[:, k, :]
            res["gaussian"].append(_pairs(q, model(moved, p, m), k))
        moved = x.clone(); moved[:, k, :] = x[perm, k, :]
        res["swap_all"].append(_pairs(q, model(moved, p, m), k))
        moved = x.clone(); moved[:, k, cov] = x[perm][:, k, cov]
        res["swap_cov"].append(_pairs(q, model(moved, p, m), k))
        moved = x.clone(); moved[:, k, cov] = x[within][:, k, cov]
        res["swap_within"].append(_pairs(q, model(moved, p, m), k))
    out = {}
    for key, v in res.items():
        v = torch.cat(v)
        out[key + "_mean"] = float(v.mean()) if len(v) else float("nan")
        out[key + "_max"] = float(v.max()) if len(v) else float("nan")
    out["zero_share_fraction"] = float((q == 0).double().mean())
    out["any_zero_market_fraction"] = float((q == 0).any(1).double().mean())
    fit.model.float()
    return out
