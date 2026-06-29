"""Representational similarity measures: RDM/RSA and linear CKA.

RSA (Kriegeskorte et al. 2008) and CKA (Kornblith et al. 2019) are the
standard, basis-invariant ways to compare two representations of the same set
of conditions, and crucially they apply identically to model activations and
to neural data, enabling non-circular model<->brain comparison.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

ArrayLike = np.ndarray


def rdm(X: ArrayLike, metric: str = "correlation") -> ArrayLike:
    """Representational dissimilarity matrix over conditions (rows of X)."""
    X = np.asarray(X, dtype=float)
    return squareform(pdist(X, metric=metric))


def rsa(
    X: ArrayLike,
    Y: ArrayLike,
    metric: str = "correlation",
    method: str = "spearman",
) -> float:
    """Representational similarity between two representations.

    Computes the (Spearman by default) correlation between the upper-triangular
    parts of the two RDMs.
    """
    rx = rdm(X, metric=metric)
    ry = rdm(Y, metric=metric)
    iu = np.triu_indices_from(rx, k=1)
    vx, vy = rx[iu], ry[iu]
    if method == "spearman":
        return float(spearmanr(vx, vy).statistic)
    if method == "pearson":
        return float(np.corrcoef(vx, vy)[0, 1])
    raise ValueError(f"unknown method: {method}")


def _center_gram(K: ArrayLike) -> ArrayLike:
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def cka_linear(X: ArrayLike, Y: ArrayLike) -> float:
    """Linear Centered Kernel Alignment between two representations.

    Invariant to orthogonal transforms and isotropic scaling; 1 = identical
    representational geometry, 0 = unrelated.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    Kx = _center_gram(X @ X.T)
    Ky = _center_gram(Y @ Y.T)
    hsic = np.sum(Kx * Ky)
    denom = np.sqrt(np.sum(Kx * Kx) * np.sum(Ky * Ky))
    if denom == 0:
        return 0.0
    return float(hsic / denom)
