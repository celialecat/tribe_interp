"""Principal angles and overlap between representational subspaces.

Used to test whether category- or modality-specific subspaces are orthogonal,
partially overlapping, or entangled (communication-subspace and
mixed-selectivity theories).
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def _orthonormal_basis(X: ArrayLike, n_components: int) -> ArrayLike:
    """Top-``n_components`` principal directions of ``X`` (n_samples, n_feat)."""
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    return Vt[:k].T  # (n_features, k), orthonormal columns


def principal_angles(
    A: ArrayLike,
    B: ArrayLike,
    n_components: int = 5,
    from_data: bool = True,
) -> ArrayLike:
    """Principal angles (radians) between two subspaces.

    If ``from_data`` (default), ``A`` and ``B`` are data matrices
    ``(n_samples, n_features)`` and the top ``n_components`` PCs define each
    subspace. Otherwise they are treated as bases with orthonormal columns.
    """
    if from_data:
        QA = _orthonormal_basis(A, n_components)
        QB = _orthonormal_basis(B, n_components)
    else:
        QA, QB = np.asarray(A), np.asarray(B)
    M = QA.T @ QB
    sv = np.linalg.svd(M, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    return np.arccos(sv)


def subspace_overlap(
    A: ArrayLike,
    B: ArrayLike,
    n_components: int = 5,
    from_data: bool = True,
) -> float:
    """Mean squared cosine of principal angles in [0, 1].

    1 = subspaces coincide, 0 = orthogonal.
    """
    angles = principal_angles(A, B, n_components=n_components, from_data=from_data)
    return float(np.mean(np.cos(angles) ** 2))
