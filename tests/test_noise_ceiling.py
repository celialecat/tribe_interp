"""Tests for noise-ceiling and effect-size estimators (statistics.noise_ceiling)."""

from __future__ import annotations

import numpy as np

from tribe_interp.statistics import (
    cohens_d_paired,
    noise_ceiling_repeats,
    noise_ceiling_splithalf,
    normalize_by_ceiling,
)


def _make_repeats(n_rep, T, P, snr, seed=0):
    """Synthetic repeated responses with a known signal-to-noise ratio."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((T, P))  # unit signal variance
    noise_sd = np.sqrt(1.0 / snr)  # so signal_power/noise_power = snr
    noise = rng.standard_normal((n_rep, T, P)) * noise_sd
    return signal[None, :, :] + noise


def test_noise_ceiling_increases_with_snr():
    low = noise_ceiling_repeats(_make_repeats(8, 400, 5, snr=0.25, seed=1))
    high = noise_ceiling_repeats(_make_repeats(8, 400, 5, snr=4.0, seed=2))
    assert np.all(high > low)
    # ceiling is a correlation upper bound in [0, 1]
    assert np.all((high >= 0) & (high <= 1))


def test_noise_ceiling_recovers_theoretical_value():
    # For SNR=s, theoretical ceiling = sqrt(s/(s+1)).
    snr = 3.0
    ceiling = noise_ceiling_repeats(_make_repeats(20, 2000, 4, snr=snr, seed=0))
    expected = np.sqrt(snr / (snr + 1))
    assert np.allclose(ceiling.mean(), expected, atol=0.05)


def test_splithalf_ceiling_high_for_clean_signal():
    ceiling = noise_ceiling_splithalf(_make_repeats(10, 500, 3, snr=9.0, seed=3))
    assert np.all(ceiling > 0.7)


def test_normalize_by_ceiling():
    scores = np.array([0.3, 0.4])
    ceiling = np.array([0.6, 0.8])
    out = normalize_by_ceiling(scores, ceiling)
    assert np.allclose(out, [0.5, 0.5])


def test_cohens_d_paired_sign_and_zero():
    a = np.array([2.0, 3.5, 4.0, 6.0, 5.0])
    b = np.array([1.0, 3.0, 3.2, 5.0, 4.0])  # a > b with variable gap
    assert cohens_d_paired(a, b) > 0
    assert cohens_d_paired(b, a) < 0
    # constant (zero-variance) difference -> undefined, returned as 0.0
    assert cohens_d_paired(a, a) == 0.0
    assert cohens_d_paired(a, a - 1.0) == 0.0
