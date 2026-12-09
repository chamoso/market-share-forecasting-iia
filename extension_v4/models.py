"""Parameterised equivariant share architectures for the forced-IIA audit.

The family factorises into three design choices that are made independently in
the published set-learning and choice-modelling literature:

  pooling       how the competitive context is summarised (element-independent
                mean/max/sum, or element-dependent attention)
  readout       how own representation and context are combined (linear or MLP)
  normalisation how scores become a composition (shift-invariant softmax, or
                the clipped-linear map U used by regression adapters)

Proposition 1 predicts exact third-party insensitivity for the combination
(element-independent pooling, linear readout, softmax) and only for it.
"""
import copy
import numpy as np
import torch
from torch import nn

POOLINGS = ("mean", "max", "sum", "attention")
READOUTS = ("linear", "mlp")
NORMALISATIONS = ("softmax", "clipped")


def masked_persistence_torch(p, mask):
    p = p * mask
    den = p.sum(1, keepdim=True)
    return torch.where(den > 0, p / den.clamp(min=1e-30), mask / mask.sum(1, keepdim=True))


def persistence(X, mask=None):
    p = X[:, 0, :].copy()
    if mask is None:
        mask = np.ones_like(p, dtype=bool)
    if not mask.any(1).all():
        raise ValueError("Empty competitive set")
    p *= mask
    den = p.sum(1, keepdims=True)
    return np.divide(p, den, out=mask.astype(float) / mask.sum(1, keepdims=True), where=den > 0)


def clipped_normalise(scores, mask):
    """U_j(z) = max(0,z_j)/sum_k max(0,z_k), uniform on the mask if all are <= 0."""
    pos = torch.relu(scores) * mask
    den = pos.sum(1, keepdim=True)
    uniform = mask / mask.sum(1, keepdim=True)
    return torch.where(den > 0, pos / den.clamp(min=1e-30), uniform)


class ContextNet(nn.Module):
    """Shared encoder, configurable pooling, readout and normalisation."""

    def __init__(self, attributes, pooling="mean", readout="mlp", normalisation="softmax",
                 residual=True, epsilon=1e-4, width=32, heads=4):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling {pooling}")
        if readout not in READOUTS:
            raise ValueError(f"unknown readout {readout}")
        if normalisation not in NORMALISATIONS:
            raise ValueError(f"unknown normalisation {normalisation}")
        self.pooling, self.readout, self.normalisation = pooling, readout, normalisation
        self.residual, self.epsilon, self.width = residual, epsilon, width
        self.encoder = nn.Sequential(
            nn.Linear(attributes, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        if pooling == "attention":
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        if readout == "linear":
            self.head = nn.Linear(2 * width, 1)
            zero_target = self.head
        else:
            self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))
            zero_target = self.head[-1]
        if residual:
            nn.init.zeros_(zero_target.weight)
            nn.init.zeros_(zero_target.bias)

    def context(self, z, mask):
        m = mask[..., None]
        if self.pooling == "attention":
            # Element-dependent context: each alternative attends to the set.
            out, _ = self.attention(z, z, z, key_padding_mask=~mask)
            return out.masked_fill(~m, 0.0)
        zm = z * m
        if self.pooling == "sum":
            pool = zm.sum(1, keepdim=True)
        elif self.pooling == "mean":
            pool = zm.sum(1, keepdim=True) / mask.sum(1)[:, None, None]
        else:  # max over present alternatives only
            pool = zm.masked_fill(~m, -torch.inf).max(1, keepdim=True).values
            pool = torch.nan_to_num(pool, neginf=0.0)
        return pool.expand_as(z)

    def scores(self, x, past, mask=None):
        if mask is None:
            mask = torch.ones_like(past, dtype=torch.bool)
        if not mask.any(1).all():
            raise ValueError("Empty competitive set")
        z = self.encoder(x.masked_fill(~mask[..., None], 0))
        s = self.head(torch.cat([z, self.context(z, mask)], -1)).squeeze(-1)
        if self.residual:
            p = masked_persistence_torch(past, mask)
            if self.normalisation == "softmax":
                s = s + torch.log(p + self.epsilon)
            else:
                s = s + p
        return s, mask

    def forward(self, x, past, mask=None):
        """Returns a composition on the simplex, supported on the mask."""
        s, mask = self.scores(x, past, mask)
        if self.normalisation == "softmax":
            return s.masked_fill(~mask, -torch.inf).softmax(1)
        return clipped_normalise(s, mask)

    def log_composition(self, x, past, mask=None):
        """Log of the predicted composition, computed without underflow.

        The third-party diagnostic compares conditional shares q_i/(q_i+q_j).
        Taken from the composition itself, that ratio becomes 0/0 whenever one
        alternative absorbs the mass and the others underflow to exact zero, so
        the diagnostic must be evaluated in log space.
        """
        s, mask = self.scores(x, past, mask)
        if self.normalisation == "softmax":
            return s.masked_fill(~mask, -torch.inf).log_softmax(1)
        return torch.log(clipped_normalise(s, mask).clamp(min=1e-300))


class OwnNet(ContextNet):
    """Identical architecture with the context block replaced by zeros."""

    def context(self, z, mask):
        return torch.zeros_like(z)
