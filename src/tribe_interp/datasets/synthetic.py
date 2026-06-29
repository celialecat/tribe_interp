"""Synthetic representations with *known* geometry.

These generators are the ground truth for unit-testing and demonstrating the
abstraction toolbox: a factorised code should yield high CCGP (abstraction)
with moderate shattering dimensionality, whereas a random high-dimensional code
should yield high shattering dimensionality but chance-level CCGP. Having
analytic expectations is what lets ``tests/`` assert correctness.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def _binary_condition_codes(n_factors: int) -> np.ndarray:
    """All 2**n_factors binary factor combinations, shape (C, n_factors)."""
    C = 2 ** n_factors
    codes = ((np.arange(C)[:, None] >> np.arange(n_factors)[::-1]) & 1).astype(float)
    return codes


def make_factorized_representation(
    n_factors: int = 3,
    n_features: int = 50,
    n_trials_per_condition: int = 40,
    noise: float = 0.3,
    seed: int = 0,
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Abstract (factorised) code: each factor maps to a fixed random direction.

    The condition centroid is a *linear* sum of per-factor vectors, so every
    factor dichotomy is encoded in a generalisable (abstract) format -> high
    CCGP. Returns ``(X, conditions, factor_codes)``.
    """
    rng = np.random.default_rng(seed)
    codes = _binary_condition_codes(n_factors)  # (C, n_factors) in {0,1}
    directions = rng.standard_normal((n_factors, n_features))
    centroids = (2 * codes - 1) @ directions  # linear, additive -> abstract
    X, conditions = _sample_trials(centroids, n_trials_per_condition, noise, rng)
    return X, conditions, codes


def make_nonlinear_mixed_representation(
    n_factors: int = 3,
    n_features: int = 50,
    n_trials_per_condition: int = 40,
    noise: float = 0.3,
    seed: int = 0,
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """High-dimensional non-linear mixed code: each condition -> random centroid.

    Random independent centroids make many dichotomies separable (high
    shattering dimensionality) but destroy cross-condition generalisation
    (chance CCGP) -- the expressivity-without-abstraction extreme.
    """
    rng = np.random.default_rng(seed)
    codes = _binary_condition_codes(n_factors)
    C = codes.shape[0]
    centroids = rng.standard_normal((C, n_features)) * np.sqrt(n_factors)
    X, conditions = _sample_trials(centroids, n_trials_per_condition, noise, rng)
    return X, conditions, codes


def _sample_trials(centroids, n_per, noise, rng):
    C, F = centroids.shape
    X = np.repeat(centroids, n_per, axis=0)
    X = X + rng.standard_normal(X.shape) * noise
    conditions = np.repeat(np.arange(C), n_per)
    return X, conditions


def make_synthetic_tribe_arrays(
    n_time: int = 200,
    modality_dims: dict | None = None,
    n_parcels: int = 1000,
    n_subjects: int = 4,
    latent_dim: int = 32,
    noise: float = 0.5,
    seed: int = 0,
) -> dict:
    """Synthetic per-modality features + BOLD generated from a shared latent.

    A shared latent trajectory drives both the (modality-specific) features and
    the per-subject BOLD through fixed random mixing matrices, so a TRIBE head
    can actually learn the mapping -- enough to exercise the full training and
    extraction pipeline without real data.
    """
    rng = np.random.default_rng(seed)
    if modality_dims is None:
        modality_dims = {"text": 3072, "audio": 1024, "video": 1408}
    latent = rng.standard_normal((n_time, latent_dim))
    # temporal smoothing to mimic autocorrelation
    kernel = np.exp(-np.arange(6) / 2.0)
    kernel /= kernel.sum()
    latent = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, latent)

    features = {}
    for m, dim in modality_dims.items():
        W = rng.standard_normal((latent_dim, dim)) / np.sqrt(latent_dim)
        features[m] = latent @ W + rng.standard_normal((n_time, dim)) * noise

    bold = {}
    Wb = rng.standard_normal((latent_dim, n_parcels)) / np.sqrt(latent_dim)
    for s in range(n_subjects):
        gain = 1 + 0.1 * rng.standard_normal(n_parcels)
        bold[s] = (latent @ Wb) * gain + rng.standard_normal((n_time, n_parcels)) * noise
    return {"features": features, "bold": bold, "latent": latent}
