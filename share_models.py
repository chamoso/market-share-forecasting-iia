"""Audited pilot: X has axes (market, attribute, competitor)."""
from itertools import permutations
from math import factorial
import numpy as np
from scipy.special import softmax, rel_entr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted


def normalize(z, method='clipped_linear'):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError('Expected finite matrix with at least one competitor')
    if method == 'softmax':
        return softmax(z, axis=1)
    if method != 'clipped_linear':
        raise ValueError(method)
    z = np.maximum(z, 0)  # no upper clipping: matches manuscript definition
    z = z / np.maximum(z.max(axis=1, keepdims=True), 1)
    total = z.sum(axis=1, keepdims=True)
    return np.divide(z, total, out=np.full_like(z, 1/z.shape[1]), where=total > 0)


def validate_x(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or min(X.shape) < 1 or not np.isfinite(X).all():
        raise ValueError('Expected finite nonempty (market, attribute, competitor) tensor')
    return X


def cyclic_features(X):
    """Competitor-major blocks, aligned with y.T.reshape(-1)."""
    n, a, b = X.shape
    return np.vstack([np.roll(X, -j, axis=2).reshape(n, a*b) for j in range(b)])


class ShareRegressor(RegressorMixin, BaseEstimator):
    """Pooled summaries are an established equivariant baseline, not a novelty claim.

    Variable b is supported between batches for individual/pooled, not within a
    padded batch. Full models have fixed b. MC is approximate, not exactly equivariant.
    """
    def __init__(self, estimator, strategy='pooled', normalization='clipped_linear',
                 symmetry='none', n_permutations=32, random_state=0):
        self.estimator = estimator
        self.strategy = strategy
        self.normalization = normalization
        self.symmetry = symmetry
        self.n_permutations = n_permutations
        self.random_state = random_state

    def _features(self, X):
        n, a, b = X.shape
        if self.strategy == 'full':
            return cyclic_features(X)
        own = X.transpose(0, 2, 1)
        if self.strategy == 'individual':
            return own.reshape(n*b, a)
        if self.strategy != 'pooled':
            raise ValueError(self.strategy)
        # Canonical reduction order prevents tiny floating-point differences from
        # crossing tree thresholds on otherwise constant/near-constant summaries.
        # Sorting is per attribute and only affects invariant summaries, not own.
        canonical = np.ascontiguousarray(np.sort(X, axis=2))
        context = np.concatenate([canonical.mean(2), canonical.std(2), canonical.max(2),
                                  np.full((n, 1), b)], axis=1)
        return np.concatenate([own, np.repeat(context[:, None, :], b, axis=1)],
                              axis=2).reshape(n*b, -1)

    def fit(self, X, y):
        X = validate_x(X)
        y = np.asarray(y, dtype=float)
        if y.shape != (X.shape[0], X.shape[2]) or not np.isfinite(y).all() or (y < 0).any() or not np.allclose(y.sum(1), 1):
            raise ValueError('Targets must lie on the simplex')
        if self.symmetry not in ('none', 'exact', 'mc'):
            raise ValueError(self.symmetry)
        if self.symmetry == 'mc' and (not isinstance(self.n_permutations, int) or self.n_permutations < 1):
            raise ValueError('n_permutations must be a positive integer')
        self.attributes_, self.competitors_ = X.shape[1:]
        self.estimator_ = clone(self.estimator)
        target = y.T.reshape(-1) if self.strategy == 'full' else y.reshape(-1)
        self.estimator_.fit(self._features(X), target)
        return self

    def _predict_once(self, X):
        n, _, b = X.shape
        scores = self.estimator_.predict(self._features(X))
        scores = scores.reshape(b, n).T if self.strategy == 'full' else scores.reshape(n, b)
        return normalize(scores, self.normalization)

    def predict(self, X):
        check_is_fitted(self, 'estimator_')
        X = validate_x(X)
        n, a, b = X.shape
        if a != self.attributes_ or (self.strategy == 'full' and b != self.competitors_):
            raise ValueError('Incompatible feature/competitor dimensions')
        if self.symmetry == 'none':
            return self._predict_once(X)
        if self.symmetry == 'exact':
            if b > 7:
                raise ValueError('Exact averaging restricted to b <= 7; use MC or pooled')
            orders, count = permutations(range(b)), factorial(b)
        else:
            rng = np.random.default_rng(self.random_state)
            count = self.n_permutations
            orders = (rng.permutation(b) for _ in range(count))
        result = np.zeros((n, b))
        for p in orders:
            p = np.asarray(p)
            result += self._predict_once(X[:, :, p])[:, np.argsort(p)]
        return result/count


def losses(y, p):
    """Per-market losses; natural-log JS divergence, not square-root JS distance."""
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape:
        raise ValueError('Shape mismatch')
    for v in (y, p):
        if v.ndim != 2 or not np.isfinite(v).all() or (v < 0).any() or not np.allclose(v.sum(1), 1):
            raise ValueError('Invalid simplex matrix')
    m = (y+p)/2
    return {'tv': np.abs(y-p).sum(1)/2,
            'mae': np.abs(y-p).mean(1),
            'js': (rel_entr(y,m).sum(1)+rel_entr(p,m).sum(1))/2}
