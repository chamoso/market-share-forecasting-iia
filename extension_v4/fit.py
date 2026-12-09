"""Training loop for the architecture family, matched across all cells."""
import copy
import numpy as np
import torch
from torch import nn
from models import ContextNet, OwnNet, persistence, masked_persistence_torch


class Fit:
    def __init__(self, pooling="mean", readout="mlp", normalisation="softmax", context=True,
                 residual=True, epsilon=1e-4, lr=1e-3, seed=0, width=32,
                 max_epochs=180, patience=20):
        self.config = dict(pooling=pooling, readout=readout, normalisation=normalisation,
                           context=context, residual=residual, epsilon=epsilon, lr=lr,
                           seed=seed, width=width, max_epochs=max_epochs, patience=patience)

    def tensors(self, X, mask=None):
        raw = np.array(X.transpose(0, 2, 1), copy=True)
        if mask is None:
            mask = np.ones((len(X), X.shape[2]), bool)
        past = persistence(X, mask)
        raw[:, :, 0] = past
        z = torch.as_tensor((raw - self.mean) / self.scale, dtype=torch.float32, device=self.device)
        return (z, torch.as_tensor(past, dtype=torch.float32, device=self.device),
                torch.as_tensor(mask, device=self.device))

    def fit(self, X, y, Xv, yv):
        c = self.config
        torch.manual_seed(c["seed"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Attention has no deterministic backward kernel; keep determinism elsewhere.
        torch.use_deterministic_algorithms(c["pooling"] != "attention", warn_only=True)
        self.mean = X.transpose(0, 2, 1).mean((0, 1), keepdims=True)
        self.scale = X.transpose(0, 2, 1).std((0, 1), keepdims=True).clip(min=1e-6)
        x, p, m = self.tensors(X)
        v, pv, mv = self.tensors(Xv)
        target = torch.tensor(y, dtype=torch.float32, device=self.device)
        valid = torch.tensor(yv, dtype=torch.float32, device=self.device)
        cls = ContextNet if c["context"] else OwnNet
        self.model = cls(X.shape[1], c["pooling"], c["readout"], c["normalisation"],
                         residual=c["residual"], epsilon=c["epsilon"], width=c["width"]).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=1e-4)

        def score():
            with torch.no_grad():
                return float((self.model(v, pv, mv) - valid).abs().sum(1).mean()) / 2

        best = score()
        state = copy.deepcopy(self.model.state_dict())
        self.best_epoch, stale = 0, 0
        for epoch in range(c["max_epochs"]):
            self.model.train()
            for ix in torch.randperm(len(x), device=self.device).split(512):
                opt.zero_grad(set_to_none=True)
                loss = self._loss(self.model(x[ix], p[ix], m[ix]), target[ix])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                opt.step()
            self.model.eval()
            value = score()
            if value < best - 1e-6:
                best, state, self.best_epoch, stale = value, copy.deepcopy(self.model.state_dict()), epoch + 1, 0
            else:
                stale += 1
            if stale >= c["patience"]:
                break
        self.model.load_state_dict(state)
        self.model.eval()
        self.validation_tv = best
        return self

    @staticmethod
    def _loss(q, y):
        """Fractional cross-entropy on the predicted composition.

        Both normalisations are trained on the same objective so that the
        comparison isolates the architecture rather than the loss.
        """
        return -(y * torch.log(q.clamp(min=1e-12))).sum(1).mean()

    def predict(self, X, mask=None):
        with torch.no_grad():
            x, p, m = self.tensors(X, mask)
            return self.model(x, p, m).cpu().numpy().astype(float)

    def diagnostics(self, X, mask=None, magnitudes=(0.5, 1.0, 2.0), max_markets=256):
        """Third-party sensitivity of the fitted model on held-out inputs."""
        from sensitivity import third_party_sensitivity
        x, p, m = self.tensors(X[:max_markets], None if mask is None else mask[:max_markets])
        return third_party_sensitivity(self.model, x, p, m, magnitudes=magnitudes)
