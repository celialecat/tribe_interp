"""Mixed-selectivity descriptors (Rigotti et al. 2013; Fusi et al. 2016).

A unit shows *non-linear mixed selectivity* when its response to a combination
of task variables is not the sum of its responses to the individual variables,
i.e. it carries a significant interaction term. The population-level prevalence
of non-linear mixing controls the dimensionality (and hence the shattering
dimensionality) of the representation.

Here variables are supplied as a design matrix of categorical/binary factors;
selectivity is assessed per unit by an ANOVA decomposition into main effects
and interactions.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def _design_matrix(factors: ArrayLike, include_interactions: bool) -> tuple[ArrayLike, list[str]]:
    """Build a (centered) design matrix from binary factors (n_samples, n_factors).

    Factors are assumed coded in {0,1}; they are centered to {-1,+1} so that
    main effects and interactions are orthogonal under a balanced design.
    """
    F = np.asarray(factors, dtype=float)
    n, k = F.shape
    Fc = 2 * F - 1  # {0,1} -> {-1,+1}
    cols = [np.ones(n)]
    names = ["intercept"]
    for j in range(k):
        cols.append(Fc[:, j])
        names.append(f"main_{j}")
    if include_interactions:
        for j in range(k):
            for jj in range(j + 1, k):
                cols.append(Fc[:, j] * Fc[:, jj])
                names.append(f"int_{j}_{jj}")
    return np.vstack(cols).T, names


def selectivity_anova(
    responses: ArrayLike,
    factors: ArrayLike,
) -> dict:
    """Per-unit variance explained by main effects vs interactions.

    ``responses`` : (n_samples, n_units). ``factors`` : (n_samples, n_factors)
    binary. Returns dict of arrays (length n_units): ``r2_main``, ``r2_inter``,
    ``r2_total``.
    """
    Y = np.asarray(responses, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    Xfull, names = _design_matrix(factors, include_interactions=True)
    Xmain, _ = _design_matrix(factors, include_interactions=False)

    def _r2(X, Y):
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        pred = X @ beta
        ss_res = np.sum((Y - pred) ** 2, axis=0)
        ss_tot = np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2, axis=0)
        return 1 - ss_res / np.where(ss_tot == 0, np.nan, ss_tot)

    r2_full = _r2(Xfull, Y)
    r2_main = _r2(Xmain, Y)
    r2_inter = np.clip(r2_full - r2_main, 0, None)
    return {
        "r2_main": r2_main,
        "r2_inter": r2_inter,
        "r2_total": r2_full,
        "term_names": names,
    }


def nonlinear_mixed_selectivity_index(
    responses: ArrayLike,
    factors: ArrayLike,
) -> ArrayLike:
    """Per-unit non-linear mixed-selectivity index in [0, 1].

    Defined as the fraction of *explained* variance carried by interaction
    terms: ``r2_inter / (r2_main + r2_inter)``. 0 = purely linear selectivity,
    1 = selectivity entirely due to non-linear conjunctions.
    """
    res = selectivity_anova(responses, factors)
    denom = res["r2_main"] + res["r2_inter"]
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = np.where(denom > 0, res["r2_inter"] / denom, 0.0)
    return idx


def linear_vs_nonlinear_selectivity(
    responses: ArrayLike,
    factors: ArrayLike,
) -> dict:
    """Population summary of linear vs non-linear selectivity.

    Returns the mean non-linear mixed-selectivity index and the fraction of
    units whose interaction variance exceeds their main-effect variance.
    """
    res = selectivity_anova(responses, factors)
    nmsi = nonlinear_mixed_selectivity_index(responses, factors)
    return {
        "mean_nmsi": float(np.nanmean(nmsi)),
        "fraction_nonlinear_dominant": float(np.nanmean(res["r2_inter"] > res["r2_main"])),
        "mean_r2_main": float(np.nanmean(res["r2_main"])),
        "mean_r2_inter": float(np.nanmean(res["r2_inter"])),
    }
