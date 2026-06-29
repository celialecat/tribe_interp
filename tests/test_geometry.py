import numpy as np

from tribe_interp.geometry import (
    cka_linear,
    eigenspectrum,
    participation_ratio,
    powerlaw_exponent,
    principal_angles,
    rsa,
    subspace_overlap,
    twonn_intrinsic_dimension,
)


def test_participation_ratio_extremes():
    rng = np.random.default_rng(0)
    # rank-1 data -> PR ~ 1
    v = rng.standard_normal((500, 1)) @ rng.standard_normal((1, 20))
    assert participation_ratio(v) < 1.5
    # isotropic data -> PR ~ d
    iso = rng.standard_normal((2000, 20))
    assert participation_ratio(iso) > 15


def test_powerlaw_recovers_known_exponent():
    n = 200
    ranks = np.arange(1, n + 1)
    eig = ranks.astype(float) ** (-1.3)
    alpha, r2 = powerlaw_exponent(eig, fit_range=(2, 100))
    assert abs(alpha - 1.3) < 0.1
    assert r2 > 0.99


def test_cka_identity_and_orthogonal_invariance():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 10))
    assert abs(cka_linear(X, X) - 1.0) < 1e-6
    Q, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    assert abs(cka_linear(X, X @ Q) - 1.0) < 1e-6


def test_rsa_identical_representations():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))
    assert rsa(X, X) > 0.99


def test_subspace_angles_orthogonal_vs_aligned():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((200, 10))
    overlap_same = subspace_overlap(A, A, n_components=3)
    assert overlap_same > 0.99
    # build data living in orthogonal coordinate blocks
    X1 = np.zeros((200, 10))
    X1[:, :3] = rng.standard_normal((200, 3))
    X2 = np.zeros((200, 10))
    X2[:, 5:8] = rng.standard_normal((200, 3))
    assert subspace_overlap(X1, X2, n_components=3) < 0.1


def test_twonn_recovers_dimension():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5))
    d = twonn_intrinsic_dimension(X)
    assert 3.5 < d < 6.5


def test_principal_angles_shape():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((100, 8))
    B = rng.standard_normal((100, 8))
    ang = principal_angles(A, B, n_components=4)
    assert ang.shape == (4,)
    assert np.all(ang >= 0) and np.all(ang <= np.pi / 2 + 1e-6)


def test_eigenspectrum_sorted_nonneg():
    rng = np.random.default_rng(0)
    eig = eigenspectrum(rng.standard_normal((100, 10)))
    assert np.all(eig >= -1e-9)
    assert np.all(np.diff(eig) <= 1e-9)
