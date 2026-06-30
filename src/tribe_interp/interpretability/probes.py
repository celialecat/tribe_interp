"""Linear probes for concept decoding from a representation.

A deliberately simple, well-regularised, cross-validated linear probe -- the
standard tool for asking *where* (which layer / population) a concept becomes
linearly decodable. Reported with a permutation null so chance level is
calibrated to the (often autocorrelated, class-imbalanced) data.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ArrayLike = np.ndarray


def linear_probe(
    X: ArrayLike,
    y: ArrayLike,
    n_splits: int = 5,
    C: float = 1.0,
    n_perm: int = 0,
    seed: int = 0,
) -> dict:
    """Cross-validated linear-probe accuracy with optional permutation null.

    Returns ``accuracy`` (mean balanced accuracy across folds) and, if
    ``n_perm > 0``, a permutation ``p_value``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    acc = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")))
    out = {"accuracy": acc}
    if n_perm > 0:
        rng = np.random.default_rng(seed)
        null = np.empty(n_perm)
        for i in range(n_perm):
            yp = rng.permutation(y)
            null[i] = float(
                np.mean(cross_val_score(clf, X, yp, cv=cv, scoring="balanced_accuracy"))
            )
        out["p_value"] = float((np.sum(null >= acc) + 1) / (n_perm + 1))
        out["null_mean"] = float(np.mean(null))
    return out
