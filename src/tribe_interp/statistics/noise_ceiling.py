"""Noise ceiling and effect-size estimation for brain-encoding analyses.

Two pieces of rigour that any fMRI-encoding publication requires:

* **Noise ceiling** -- the maximum prediction performance achievable given the
  measurement reliability of the BOLD signal. Raw encoding scores are
  uninterpretable without it: a parcel with low explainable signal caps the
  attainable correlation. We provide a repeats-based ceiling (variance of the
  trial-averaged signal vs single-trial variance) and a split-half ceiling,
  both standard in the encoding-model literature (Schoppe et al. 2016;
  Lage-Castellanos et al. 2019). Reported encoding performance should be
  *normalised* by this ceiling.

* **Effect sizes** -- p-values alone are insufficient; reviewers expect
  standardised effect sizes (Cohen's d for paired contrasts) alongside
  confidence intervals.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def noise_ceiling_repeats(repeats: ArrayLike) -> np.ndarray:
    """Signal-power noise ceiling from repeated presentations of the same stimuli.

    Parameters
    ----------
    repeats:
        Array ``(n_repeats, n_timepoints, n_parcels)`` of BOLD responses to the
        *same* stimulus sequence presented ``n_repeats`` times.

    Returns
    -------
    ceiling:
        ``(n_parcels,)`` upper bound on the Pearson correlation an encoding
        model can achieve, ``sqrt(SNR / (SNR + 1))`` with the signal/noise
        powers estimated by the unbiased estimator of Schoppe et al. (2016).
    """
    repeats = np.asarray(repeats, dtype=float)
    if repeats.ndim != 3:
        raise ValueError("repeats must be (n_repeats, n_timepoints, n_parcels)")
    n_rep = repeats.shape[0]
    if n_rep < 2:
        raise ValueError("need >= 2 repeats to estimate a noise ceiling")
    # Total variance of the mean response and mean of per-repeat variances.
    mean_resp = repeats.mean(axis=0)  # (T, P)
    var_mean = mean_resp.var(axis=0, ddof=1)  # (P,)
    # Noise power: average across repeats of the residual variance per timepoint.
    resid = repeats - mean_resp[None, :, :]
    noise_power = resid.var(axis=1, ddof=1).mean(axis=0)  # (P,)
    # Unbiased signal power (Schoppe 2016): var(mean) - noise_power / n_rep.
    signal_power = var_mean - noise_power / n_rep
    signal_power = np.clip(signal_power, 0.0, None)
    snr = np.divide(
        signal_power, noise_power,
        out=np.zeros_like(signal_power), where=noise_power > 0,
    )
    return np.sqrt(snr / (snr + 1.0))


def noise_ceiling_splithalf(
    repeats: ArrayLike,
    n_iter: int = 50,
    seed: int | np.random.Generator | None = 0,
) -> np.ndarray:
    """Split-half noise ceiling (Spearman-Brown corrected), per parcel.

    Splits the repeats into two halves, correlates their trial-averages per
    parcel, applies the Spearman-Brown correction, and averages over random
    splits. A simple, assumption-light complement to :func:`noise_ceiling_repeats`.
    """
    repeats = np.asarray(repeats, dtype=float)
    if repeats.ndim != 3:
        raise ValueError("repeats must be (n_repeats, n_timepoints, n_parcels)")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n_rep, _, n_parcels = repeats.shape
    if n_rep < 2:
        raise ValueError("need >= 2 repeats")
    half = n_rep // 2
    out = np.zeros((n_iter, n_parcels))
    for it in range(n_iter):
        perm = rng.permutation(n_rep)
        a = repeats[perm[:half]].mean(axis=0)
        b = repeats[perm[half : 2 * half]].mean(axis=0)
        for p in range(n_parcels):
            r = np.corrcoef(a[:, p], b[:, p])[0, 1]
            # Spearman-Brown: reliability of the full set from half-half corr.
            out[it, p] = 2 * r / (1 + r) if r > -1 else 0.0
    ceil = np.clip(out.mean(axis=0), 0.0, 1.0)
    return np.sqrt(ceil)


def normalize_by_ceiling(scores: ArrayLike, ceiling: ArrayLike, eps: float = 1e-6) -> np.ndarray:
    """Normalise encoding ``scores`` by the per-parcel ``ceiling`` (clip to [0, 1+])."""
    scores = np.asarray(scores, dtype=float)
    ceiling = np.asarray(ceiling, dtype=float)
    return np.divide(scores, np.clip(ceiling, eps, None))


def cohens_d_paired(a: ArrayLike, b: ArrayLike) -> float:
    """Cohen's d for a paired comparison (mean difference / SD of differences)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    diff = a - b
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(diff.mean() / sd)
