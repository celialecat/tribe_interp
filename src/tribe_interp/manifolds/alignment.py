"""Neural-manifold alignment across subjects/sessions (Gallego et al. 2018, 2020).

Tests whether the low-dimensional latent manifolds underlying two
representations (e.g. two TRIBE subjects, or model vs brain) are the same up to
a rotation -- the manifold theory's central claim of preserved latent structure
across individuals. TRIBE's per-subject readout makes this directly testable.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes

ArrayLike = np.ndarray


def procrustes_distance(A: ArrayLike, B: ArrayLike) -> float:
    """Normalised Procrustes disparity after optimal rotation+scaling.

    0 = identical up to rotation/scale, 1 = unrelated. Both inputs are
    ``(n_conditions, n_dims)`` with rows in correspondence.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    A = A - A.mean(0)
    B = B - B.mean(0)
    A /= np.linalg.norm(A)
    B /= np.linalg.norm(B)
    R, scale = orthogonal_procrustes(A, B)
    disparity = np.sum((A @ R - B) ** 2)
    return float(disparity)


def manifold_alignment(
    Xa: ArrayLike,
    Xb: ArrayLike,
    n_components: int = 10,
) -> dict:
    """Alignment between two manifolds via PCA + Procrustes.

    Projects each representation onto its top ``n_components`` PCs (rows in
    correspondence across the two inputs), then measures Procrustes disparity.
    Returns the disparity and an alignment score ``1 - disparity``.
    """
    from sklearn.decomposition import PCA

    Xa, Xb = np.asarray(Xa, dtype=float), np.asarray(Xb, dtype=float)
    k = min(n_components, Xa.shape[1], Xb.shape[1], Xa.shape[0] - 1)
    Pa = PCA(n_components=k).fit_transform(Xa)
    Pb = PCA(n_components=k).fit_transform(Xb)
    d = procrustes_distance(Pa, Pb)
    return {"procrustes_disparity": d, "alignment": 1 - d, "n_components": k}
