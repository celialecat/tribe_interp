"""Dimensionality and eigenspectrum descriptors of a representation.

These quantities are the bridge between the *high-dimensional population
coding* (Stringer et al. 2019) and *neural manifold* (Gallego et al. 2017)
theories: the participation ratio summarises effective dimensionality, the
power-law exponent of the eigenspectrum tests Stringer's prediction, and the
TwoNN estimator gives a non-linear intrinsic-dimension estimate.

All functions take ``X`` of shape ``(n_samples, n_features)``.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def eigenspectrum(X: ArrayLike, center: bool = True) -> ArrayLike:
    """Eigenvalues of the covariance of ``X``, sorted descending (>= 0)."""
    X = np.asarray(X, dtype=float)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    n = X.shape[0]
    # eigenvalues of (1/(n-1)) X^T X via SVD for numerical stability
    s = np.linalg.svd(X, full_matrices=False, compute_uv=False)
    eig = (s ** 2) / max(n - 1, 1)
    return np.sort(eig)[::-1]


def participation_ratio(X: ArrayLike | None = None, eigvals: ArrayLike | None = None) -> float:
    """Participation ratio PR = (sum lambda)^2 / sum(lambda^2).

    Effective dimensionality: PR = 1 when all variance is in one direction,
    PR = d when variance is spread equally over d directions.
    """
    if eigvals is None:
        if X is None:
            raise ValueError("provide either X or eigvals")
        eigvals = eigenspectrum(X)
    eigvals = np.asarray(eigvals, dtype=float)
    eigvals = eigvals[eigvals > 0]
    if eigvals.size == 0:
        return 0.0
    return float((eigvals.sum() ** 2) / np.sum(eigvals ** 2))


def powerlaw_exponent(
    eigvals: ArrayLike,
    fit_range: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """Fit ``lambda_n ~ n^{-alpha}`` by OLS in log-log space.

    Stringer et al. (2019) report alpha slightly above 1 for mouse V1 under
    natural images, interpreted as the boundary of a smooth, high-dimensional
    code. Returns ``(alpha, r_squared)``.

    ``fit_range`` is an index window ``(start, stop)`` (1-based ranks) over
    which to fit, defaulting to ranks [2, n//2] to avoid the (often atypical)
    leading eigenvalue and the noise floor tail.
    """
    eigvals = np.asarray(eigvals, dtype=float)
    eigvals = eigvals[eigvals > 0]
    n = eigvals.size
    if n < 4:
        return float("nan"), float("nan")
    if fit_range is None:
        start, stop = 2, max(4, n // 2)
    else:
        start, stop = fit_range
    ranks = np.arange(1, n + 1)
    mask = (ranks >= start) & (ranks <= stop)
    log_n = np.log(ranks[mask])
    log_l = np.log(eigvals[mask])
    A = np.vstack([log_n, np.ones_like(log_n)]).T
    coef, *_ = np.linalg.lstsq(A, log_l, rcond=None)
    slope = coef[0]
    pred = A @ coef
    ss_res = np.sum((log_l - pred) ** 2)
    ss_tot = np.sum((log_l - log_l.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return float(-slope), r2


def twonn_intrinsic_dimension(
    X: ArrayLike,
    discard_fraction: float = 0.1,
    seed: int | None = 0,
) -> float:
    """TwoNN intrinsic-dimension estimator (Facco et al. 2017).

    Uses the ratio ``mu = r2 / r1`` of the distances to the second and first
    nearest neighbours. Under a locally uniform density, ``log(mu)`` is
    exponentially distributed with rate equal to the intrinsic dimension,
    estimated here by a linear fit of the empirical CDF.
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n < 10:
        return float("nan")
    tree = cKDTree(X)
    # k=3 -> self (0), first NN, second NN
    dists, _ = tree.query(X, k=3)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = (r1 > 0)
    mu = r2[valid] / r1[valid]
    mu = mu[mu > 1]  # numerical guard
    mu_sorted = np.sort(mu)
    n_eff = mu_sorted.size
    # empirical CDF, discard the top fraction (heavy tail) before fitting
    F = np.arange(1, n_eff + 1) / (n_eff + 1)
    keep = int(n_eff * (1 - discard_fraction))
    x = np.log(mu_sorted[:keep])
    y = -np.log(1 - F[:keep])
    # line through origin: y = d * x  ->  d = (x.y)/(x.x)
    d = float(np.dot(x, y) / np.dot(x, x))
    return d
