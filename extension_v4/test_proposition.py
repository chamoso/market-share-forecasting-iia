"""Deterministic verification of Proposition 1 and its boundary conditions."""
import unittest
import torch
import models
from sensitivity import third_party_sensitivity, context_gradient_norm

torch.manual_seed(0)
A, B, N = 5, 6, 64


def batch(dtype=torch.float32):
    return torch.randn(N, B, A, dtype=dtype), torch.rand(N, B, dtype=dtype)


class TestForcedIIA(unittest.TestCase):
    def test_linear_softmax_is_exactly_third_party_insensitive(self):
        """Proposition 1: element-independent pooling + linear readout + softmax."""
        # The claim is an algebraic identity, so it is verified in double
        # precision. In float32 a large pooled term and a wide perturbation can
        # destroy the own-feature signal by catastrophic cancellation; that is a
        # precision artefact, not a violation, and it is reported separately.
        x, past = batch(torch.float64)
        for pooling in ("mean", "max", "sum"):
            for residual in (True, False):
                net = models.ContextNet(A, pooling, "linear", "softmax", residual=residual).double()
                _randomise(net)
                s = third_party_sensitivity(net, x, past)
                self.assertLess(s, 1e-12, f"{pooling}/residual={residual} moved by {s:.3e}")
                g = context_gradient_norm(net, x, past)
                self.assertLess(g, 1e-12, f"{pooling} gradient {g:.3e}")

    def test_context_model_equals_own_model_under_proposition(self):
        """Corollary: the pooled context is unidentifiable, predictions coincide."""
        x, past = batch(torch.float64)
        for pooling in ("mean", "max", "sum"):
            ctx = models.ContextNet(A, pooling, "linear", "softmax", residual=True).double()
            _randomise(ctx)
            own = models.OwnNet(A, pooling, "linear", "softmax", residual=True).double()
            own.load_state_dict(ctx.state_dict())
            # Zero the context half of the readout: this is the context-free model.
            with torch.no_grad():
                own.head.weight[:, ctx.width:] = 0
            self.assertTrue(torch.allclose(ctx(x, past), own(x, past), atol=1e-12))

    def test_nonlinear_readout_breaks_forced_iia(self):
        x, past = batch()
        for pooling in ("mean", "max", "sum"):
            net = models.ContextNet(A, pooling, "mlp", "softmax", residual=False)
            _randomise(net)
            self.assertGreater(third_party_sensitivity(net, x, past), 1e-3)

    def test_non_shift_invariant_normalisation_breaks_forced_iia(self):
        """The clipped-linear map U is not shift invariant, so context survives."""
        x, past = batch()
        for pooling in ("mean", "max", "sum"):
            net = models.ContextNet(A, pooling, "linear", "clipped", residual=False)
            _randomise(net)
            self.assertGreater(third_party_sensitivity(net, x, past), 1e-3)

    def test_element_dependent_context_breaks_forced_iia(self):
        """Attention pooling gives each alternative its own context."""
        x, past = batch()
        net = models.ContextNet(A, "attention", "linear", "softmax", residual=False)
        _randomise(net)
        self.assertGreater(third_party_sensitivity(net, x, past), 1e-3)

    def test_permutation_equivariance_holds_in_the_degenerate_model(self):
        """Equivariance tests cannot detect the degeneracy: both models pass."""
        x, past = batch()
        perm = torch.randperm(B)
        for readout in ("linear", "mlp"):
            net = models.ContextNet(A, "mean", readout, "softmax", residual=True)
            _randomise(net)
            a = net(x, past)[:, perm]
            b = net(x[:, perm], past[:, perm])
            self.assertTrue(torch.allclose(a, b, atol=1e-5), readout)

    def test_padding_equivalence_holds_in_the_degenerate_model(self):
        x, past = batch()
        mask = torch.ones(N, B, dtype=torch.bool)
        mask[:, -1] = False
        for readout in ("linear", "mlp"):
            net = models.ContextNet(A, "mean", readout, "softmax", residual=True)
            _randomise(net)
            full = net(x, past, mask)[:, :-1]
            trimmed = net(x[:, :-1], past[:, :-1], mask[:, :-1])
            self.assertTrue(torch.allclose(full, trimmed, atol=1e-5), readout)


    def test_identity_survives_wide_perturbations_in_log_space(self):
        """Underflow, not the algebra, is what a naive ratio diagnostic detects."""
        x, past = batch(torch.float64)
        net = models.ContextNet(A, "mean", "linear", "softmax", residual=True).double()
        _randomise(net)
        self.assertLess(third_party_sensitivity(net, x, past, magnitudes=(8.0, 16.0)), 1e-12)

    def test_naive_ratio_diagnostic_reports_a_spurious_violation(self):
        """Motivates the log-space index: the direct ratio underflows to 0/0."""
        x, past = batch(torch.float64)
        net = models.ContextNet(A, "mean", "linear", "softmax", residual=True).double()
        _randomise(net)
        gen = torch.Generator().manual_seed(0)
        noise = torch.randn(x.shape, generator=gen, dtype=torch.float64) * 16.0
        moved = x.clone()
        moved[:, 2, :] = x[:, 2, :] + noise[:, 2, :]
        naive = lambda q: q[:, 0] / (q[:, 0] + q[:, 1]).clamp(min=1e-30)
        spurious = (naive(net(moved, past)) - naive(net(x, past))).abs().max()
        self.assertGreater(float(spurious.detach()), 1e-3)


def _randomise(net):
    """Undo the zero initialisation so the readout is a generic linear map."""
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
