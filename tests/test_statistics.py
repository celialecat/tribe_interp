import numpy as np

from tribe_interp.statistics import (
    block_permutation_pvalue,
    bootstrap_ci,
    fdr_bh,
    paired_permutation_pvalue,
)


def test_fdr_monotone_and_controls():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
    reject, q = fdr_bh(p, alpha=0.05)
    assert q.shape == p.shape
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)  # monotone in sorted order
    assert reject[0] and not reject[-1]


def test_fdr_all_null_rejects_few():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    reject, _ = fdr_bh(p, alpha=0.05)
    assert reject.mean() < 0.05


def test_block_permutation_detects_real_association():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(500))  # autocorrelated
    y = x + rng.standard_normal(500) * 0.1
    obs, p, null = block_permutation_pvalue(x, y, n_perm=200, block_len=20)
    assert obs > 0.8
    assert p < 0.05
    assert null.shape == (200,)


def _ar1(n, phi, rng):
    """Stationary AR(1) series (block permutation assumes approx. stationarity)."""
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    return x


def test_block_permutation_null_is_calibrated():
    # Two *independent stationary* autocorrelated series should not be flagged
    # as significantly associated (random walks are non-stationary and would
    # produce spurious regression, so AR(1) is the appropriate calibration).
    rng = np.random.default_rng(1)
    x = _ar1(500, 0.8, rng)
    y = _ar1(500, 0.8, rng)
    _, p, _ = block_permutation_pvalue(x, y, n_perm=300, block_len=20,
                                       alternative="two-sided")
    assert p > 0.05


def test_paired_permutation():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(100) + 0.8
    b = rng.standard_normal(100)
    obs, p = paired_permutation_pvalue(a, b, n_perm=2000)
    assert obs > 0
    assert p < 0.05


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    data = rng.standard_normal(500) + 2.0
    point, lo, hi = bootstrap_ci(data, n_boot=1000)
    assert lo < point < hi
    assert lo < 2.0 < hi
