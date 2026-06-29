"""Resampling-based statistics tailored to fMRI time series.

Two properties of BOLD data make naive i.i.d. statistics invalid:

1. Strong temporal autocorrelation (the haemodynamic response function smooths
   activity over ~6-10 s). I.i.d. permutation of time points therefore
   destroys autocorrelation and yields anticonservative p-values.
2. Very many simultaneous tests (1000 parcels), requiring multiple-comparison
   control.

This module provides block / circular-shift permutation tests that preserve
autocorrelation, a paired permutation test, Benjamini-Hochberg FDR, and a
generic bootstrap confidence interval.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

ArrayLike = np.ndarray


def _as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def circular_shift_null(
    x: ArrayLike,
    n_perm: int = 1000,
    seed: int | np.random.Generator | None = 0,
) -> ArrayLike:
    """Return ``n_perm`` circularly shifted copies of a 1-D time series.

    Circular (wrap-around) shifts preserve the autocorrelation structure of
    ``x`` while destroying any temporal alignment with an external regressor,
    which is the appropriate null for time-series association tests.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("circular_shift_null expects a 1-D array")
    rng = _as_rng(seed)
    n = x.shape[0]
    shifts = rng.integers(1, n, size=n_perm)
    return np.stack([np.roll(x, int(s)) for s in shifts], axis=0)


def block_permutation_pvalue(
    x: ArrayLike,
    y: ArrayLike,
    statistic: Callable[[ArrayLike, ArrayLike], float] | None = None,
    n_perm: int = 1000,
    block_len: int = 20,
    alternative: str = "greater",
    seed: int | np.random.Generator | None = 0,
) -> tuple[float, float, ArrayLike]:
    """Block-permutation test for association between two time series.

    ``x`` is permuted in contiguous blocks of length ``block_len`` (preserving
    short-range autocorrelation within blocks) and the statistic is recomputed
    against the fixed ``y``. Returns ``(observed, p_value, null_distribution)``.

    The default statistic is the Pearson correlation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    if statistic is None:
        def statistic(a: ArrayLike, b: ArrayLike) -> float:
            return float(np.corrcoef(a, b)[0, 1])

    rng = _as_rng(seed)
    observed = statistic(x, y)
    n = x.shape[0]
    n_blocks = int(np.ceil(n / block_len))

    null = np.empty(n_perm)
    for i in range(n_perm):
        # Shuffle block order, then trim back to length n.
        order = rng.permutation(n_blocks)
        permuted = np.concatenate(
            [x[b * block_len : (b + 1) * block_len] for b in order]
        )[:n]
        null[i] = statistic(permuted, y)

    p = _pvalue_from_null(observed, null, alternative)
    return observed, p, null


def paired_permutation_pvalue(
    a: ArrayLike,
    b: ArrayLike,
    n_perm: int = 10000,
    alternative: str = "two-sided",
    seed: int | np.random.Generator | None = 0,
) -> tuple[float, float]:
    """Paired sign-flip permutation test on the mean difference ``a - b``.

    Appropriate for within-subject / within-parcel paired comparisons (e.g.
    multimodal vs unimodal encoding score for matched parcels).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    rng = _as_rng(seed)
    diff = a - b
    observed = float(np.mean(diff))
    null = np.empty(n_perm)
    for i in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=diff.shape)
        null[i] = float(np.mean(signs * diff))
    p = _pvalue_from_null(observed, null, alternative)
    return observed, p


def _pvalue_from_null(observed: float, null: ArrayLike, alternative: str) -> float:
    null = np.asarray(null)
    n = null.size
    if alternative == "greater":
        count = np.sum(null >= observed)
    elif alternative == "less":
        count = np.sum(null <= observed)
    elif alternative == "two-sided":
        count = np.sum(np.abs(null) >= abs(observed))
    else:
        raise ValueError(f"unknown alternative: {alternative}")
    # Add-one smoothing avoids p == 0 (Phipson & Smyth 2010).
    return float((count + 1) / (n + 1))


def fdr_bh(pvalues: ArrayLike, alpha: float = 0.05) -> tuple[ArrayLike, ArrayLike]:
    """Benjamini-Hochberg FDR control.

    Returns ``(reject, qvalues)`` where ``reject`` is a boolean mask of
    hypotheses rejected at level ``alpha`` and ``qvalues`` are the adjusted
    p-values (monotone, clipped to <= 1).
    """
    p = np.asarray(pvalues, dtype=float)
    flat = p.ravel()
    m = flat.size
    order = np.argsort(flat)
    ranked = flat[order]
    q = ranked * m / (np.arange(1, m + 1))
    # enforce monotonicity from the largest q downward
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    qvalues = np.empty(m)
    qvalues[order] = q
    reject = qvalues <= alpha
    return reject.reshape(p.shape), qvalues.reshape(p.shape)


def bootstrap_ci(
    data: ArrayLike,
    statistic: Callable[[ArrayLike], float] | None = None,
    n_boot: int = 10000,
    ci: float = 0.95,
    axis: int = 0,
    seed: int | np.random.Generator | None = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval.

    Resamples rows (along ``axis``) with replacement. Returns
    ``(point_estimate, lo, hi)``. Use ``axis`` to bootstrap over runs/sessions
    rather than over autocorrelated time points.
    """
    data = np.asarray(data, dtype=float)
    if statistic is None:
        statistic = np.mean
    rng = _as_rng(seed)
    point = float(statistic(data))
    n = data.shape[axis]
    boot = np.empty(n_boot)
    idx_all = np.arange(n)
    for i in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        resampled = np.take(data, idx, axis=axis)
        boot[i] = float(statistic(resampled))
    lo = float(np.percentile(boot, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boot, 100 * (1 + ci) / 2))
    return point, lo, hi
