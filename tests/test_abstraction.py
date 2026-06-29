
from tribe_interp.abstraction import (
    abstraction_geometry,
    ccgp,
    enumerate_balanced_dichotomies,
    shattering_dimensionality,
)
from tribe_interp.datasets import (
    make_factorized_representation,
    make_nonlinear_mixed_representation,
)


def test_enumerate_balanced_dichotomies_count():
    # C=4 -> (4 choose 2)/2 = 3 balanced dichotomies
    d = enumerate_balanced_dichotomies(4)
    assert len(d) == 3
    for m in d:
        assert m.sum() == 2


def test_factorized_has_high_ccgp():
    X, cond, codes = make_factorized_representation(n_factors=3, n_features=40, seed=0)
    res = ccgp(X, cond, codes[:, 0].astype(bool))
    assert res["mean"] > 0.85


def test_nonlinear_mixed_has_chance_ccgp_but_high_sd():
    X, cond, codes = make_nonlinear_mixed_representation(n_factors=3, n_features=40, seed=0)
    cc = ccgp(X, cond, codes[:, 0].astype(bool))
    sd = shattering_dimensionality(X, cond, max_dichotomies=50, seed=0)
    assert cc["mean"] < 0.7  # generalisation fails
    assert sd["mean"] > 0.85  # but most dichotomies are separable


def test_double_dissociation_ccgp():
    Xf, cf, kf = make_factorized_representation(n_factors=3, n_features=40, seed=1)
    Xm, cm, km = make_nonlinear_mixed_representation(n_factors=3, n_features=40, seed=1)
    ccgp_f = ccgp(Xf, cf, kf[:, 0].astype(bool))["mean"]
    ccgp_m = ccgp(Xm, cm, km[:, 0].astype(bool))["mean"]
    assert ccgp_f > ccgp_m + 0.15


def test_abstraction_geometry_pvalues():
    X, cond, codes = make_factorized_representation(n_factors=3, n_features=40, seed=0)
    res = abstraction_geometry(X, cond, codes[:, 0].astype(bool), n_perm=100, max_dichotomies=20)
    assert res.ccgp > 0.85
    assert res.ccgp_p < 0.15
