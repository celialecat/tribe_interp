import numpy as np

from tribe_interp.mixed_selectivity import (
    linear_vs_nonlinear_selectivity,
    nonlinear_mixed_selectivity_index,
)
from tribe_interp.multimodal import (
    additivity_residual,
    redundancy_synergy_index,
    shared_subspace_cca,
)


def _make_code(interaction_strength, seed=0, n_units=64, n_factors=3, n=2000, noise=0.3):
    rng = np.random.default_rng(seed)
    factors = rng.integers(0, 2, size=(n, n_factors)).astype(float)
    Fc = 2 * factors - 1
    resp = Fc @ rng.standard_normal((n_factors, n_units))
    for j in range(n_factors):
        for jj in range(j + 1, n_factors):
            resp += (Fc[:, j] * Fc[:, jj])[:, None] * (rng.standard_normal(n_units) * interaction_strength)
    resp += rng.standard_normal(resp.shape) * noise
    return resp, factors


def test_nmsi_additive_is_low():
    resp, factors = _make_code(0.0)
    assert np.nanmean(nonlinear_mixed_selectivity_index(resp, factors)) < 0.15


def test_nmsi_nonlinear_is_high():
    resp, factors = _make_code(2.0)
    assert np.nanmean(nonlinear_mixed_selectivity_index(resp, factors)) > 0.3


def test_population_summary_keys():
    resp, factors = _make_code(1.0)
    s = linear_vs_nonlinear_selectivity(resp, factors)
    assert {"mean_nmsi", "fraction_nonlinear_dominant", "mean_r2_main", "mean_r2_inter"} <= set(s)


def test_synergy_positive_for_nonlinear_target():
    rng = np.random.default_rng(0)
    n = 1500
    Xa = rng.standard_normal((n, 10))
    Xb = rng.standard_normal((n, 10))
    y = Xa[:, 0] + Xb[:, 0] + 2.0 * (Xa[:, 1] * Xb[:, 1]) + rng.standard_normal(n) * 0.3
    assert redundancy_synergy_index(Xa, Xb, y) > 0.05


def test_additive_target_has_small_residual():
    rng = np.random.default_rng(0)
    n = 1500
    Xa = rng.standard_normal((n, 10))
    Xb = rng.standard_normal((n, 10))
    y = Xa[:, 0] + Xb[:, 0] + rng.standard_normal(n) * 0.3
    res = additivity_residual(Xa, Xb, y)
    assert abs(res["nonadditive_residual"]) < 0.05


def test_shared_subspace_detects_alignment():
    rng = np.random.default_rng(0)
    n, k = 1000, 4
    shared = rng.standard_normal((n, k))
    Xa = shared @ rng.standard_normal((k, 12)) + rng.standard_normal((n, 12)) * 0.3
    Xb = shared @ rng.standard_normal((k, 12)) + rng.standard_normal((n, 12)) * 0.3
    assert shared_subspace_cca(Xa, Xb, n_components=k)["mean"] > 0.7
