"""Multimodal-integration descriptors.

Distinguishes *redundant* multimodal coding (modalities carry overlapping
information) from *synergistic* coding (the joint representation carries
information absent from either modality alone) -- the operational version of
the "is integration a shared subspace or a dedicated computation?" question.

The synergy index here is a predictive-performance analogue of Partial
Information Decomposition (Williams & Beer 2010). Crucially, detecting synergy
requires a *joint* model able to represent cross-modal interactions: two purely
additive (per-modality) linear models can never recover a target that depends
on a product ``x_a * x_b``. We therefore augment the joint model with explicit
cross-modal product features (after optional PCA compression of each modality),
and define synergy as the predictive gain of that interaction-aware joint model
over the best additive baseline. Positive => super-additive (synergistic);
~0 => additive; the marginal-vs-joint gap captures redundancy.
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ArrayLike = np.ndarray


def _cv_r2(X: ArrayLike, y: ArrayLike, alpha: float, n_splits: int, seed: int) -> float:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in kf.split(X):
        model = Ridge(alpha=alpha)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        ss_res = np.sum((y[te] - pred) ** 2)
        ss_tot = np.sum((y[te] - y[tr].mean()) ** 2)
        scores.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return float(np.nanmean(scores))


def _cross_features(Xa: ArrayLike, Xb: ArrayLike, n_cross_components: int) -> ArrayLike:
    """Pairwise cross-modal products after compressing each modality with PCA.

    Keeps the interaction-feature count to ``n_cross_components**2`` so the test
    remains tractable on high-dimensional features.
    """
    ka = min(n_cross_components, Xa.shape[1])
    kb = min(n_cross_components, Xb.shape[1])
    Za = PCA(n_components=ka).fit_transform(Xa) if Xa.shape[1] > ka else Xa
    Zb = PCA(n_components=kb).fit_transform(Xb) if Xb.shape[1] > kb else Xb
    # standardise so products are well scaled
    Za = (Za - Za.mean(0)) / (Za.std(0) + 1e-8)
    Zb = (Zb - Zb.mean(0)) / (Zb.std(0) + 1e-8)
    cross = (Za[:, :, None] * Zb[:, None, :]).reshape(Za.shape[0], -1)
    return cross


def additivity_residual(
    Xa: ArrayLike,
    Xb: ArrayLike,
    y: ArrayLike,
    alpha: float = 1.0,
    n_splits: int = 5,
    n_cross_components: int = 8,
    seed: int = 0,
) -> dict:
    """Test whether a target ``y`` is predicted additively from two modalities.

    Compares an interaction-aware joint model R2(``[Xa, Xb, Xa(x)Xb]`` -> y) to
    a *linear* joint model R2(``[Xa, Xb]`` -> y). The residual (interaction gain)
    quantifies non-additive (synergistic) integration, isolated from redundancy.
    """
    Xa, Xb, y = map(lambda a: np.asarray(a, dtype=float), (Xa, Xb, y))
    r2_a = _cv_r2(Xa, y, alpha, n_splits, seed)
    r2_b = _cv_r2(Xb, y, alpha, n_splits, seed)
    # Linear joint model captures *all additive* information from both
    # modalities (correctly handling redundancy/correlation between them).
    r2_joint_linear = _cv_r2(np.hstack([Xa, Xb]), y, alpha, n_splits, seed)
    # Interaction-aware joint model adds cross-modal products.
    cross = _cross_features(Xa, Xb, n_cross_components)
    r2_joint_interaction = _cv_r2(np.hstack([Xa, Xb, cross]), y, alpha, n_splits, seed)

    # Sum-of-marginals baseline reported as a diagnostic only: it double-counts
    # shared information when the modalities are correlated, so it must NOT be
    # used as the synergy reference.
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    add_scores = []
    for tr, te in kf.split(Xa):
        ma, mb = Ridge(alpha=alpha), Ridge(alpha=alpha)
        ma.fit(Xa[tr], y[tr])
        mb.fit(Xb[tr], y[tr])
        pred = ma.predict(Xa[te]) + mb.predict(Xb[te]) - y[tr].mean()
        ss_res = np.sum((y[te] - pred) ** 2)
        ss_tot = np.sum((y[te] - y[tr].mean()) ** 2)
        add_scores.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    r2_additive_marginals = float(np.nanmean(add_scores))

    return {
        "r2_a": r2_a,
        "r2_b": r2_b,
        "r2_joint_linear": r2_joint_linear,
        "r2_joint_interaction": r2_joint_interaction,
        "r2_additive_marginals": r2_additive_marginals,
        # synergy = gain from cross-modal interactions beyond additive linear info
        "nonadditive_residual": r2_joint_interaction - r2_joint_linear,
    }


def redundancy_synergy_index(
    Xa: ArrayLike,
    Xb: ArrayLike,
    y: ArrayLike,
    alpha: float = 1.0,
    n_splits: int = 5,
    seed: int = 0,
) -> float:
    """Synergy (>0) vs redundancy (<0) index.

    Returns the non-additive residual of :func:`additivity_residual`: the
    predictive gain of the interaction-aware joint model over the additive
    baseline, which is positive under net synergy and ~0 under additivity.
    """
    res = additivity_residual(Xa, Xb, y, alpha=alpha, n_splits=n_splits, seed=seed)
    return res["nonadditive_residual"]


def shared_subspace_cca(
    Xa: ArrayLike,
    Xb: ArrayLike,
    n_components: int = 5,
) -> dict:
    """Canonical correlations between two modality representations.

    High canonical correlations indicate an aligned *shared subspace* across
    modalities (supramodal code); low correlations indicate modality-specific
    subspaces. Returns the canonical correlations and their mean.
    """
    Xa, Xb = np.asarray(Xa, dtype=float), np.asarray(Xb, dtype=float)
    k = min(n_components, Xa.shape[1], Xb.shape[1])
    cca = CCA(n_components=k, max_iter=2000)
    Ua, Ub = cca.fit_transform(Xa, Xb)
    corrs = np.array([np.corrcoef(Ua[:, i], Ub[:, i])[0, 1] for i in range(k)])
    return {"canonical_correlations": corrs, "mean": float(np.mean(np.abs(corrs)))}
